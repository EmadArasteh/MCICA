# MCICA Step 2 v2 Integrated Guide

This file is the single integrated Step 2 guide. It replaces the former split notes in `Improvementv2.md`, `Improvementv3.md`, and the older `README_v2.md`.

## What Step 2 is

Step 2 is the activation-aware, brain-mask-restricted multisubject MCICA benchmark rooted at:

`/scratch/earasteh/MCICA/Step 2`

It keeps the historical Version 1 motion-correction comparison, then extends it with:

- subject-specific brain-mask evaluation
- synthetic activation ground truth
- activation-preservation metrics
- regression-leakage and variance-scatter diagnostics
- expanded amortized features
- adaptive static, iterative, direct-refine, and hybrid variants
- FSL MCFLIRT comparison when enabled
- an expanded post hoc comparison module and extended report generation

The canonical result root is:

`/scratch/earasteh/MCICA/Step 2/Results/current`

The synced user-facing report root is:

`/scratch/earasteh/MCICA/Step 2/Report`

## One Script Only

The single shell entrypoint is:

`/scratch/earasteh/MCICA/Step 2/run_full_motion_corrections_v2.sh`

It now covers all setup and execution needs:

- create or refresh the Step 2 virtual environment
- run debug or full local jobs
- submit full Slurm jobs
- rebuild the report from saved corrected outputs

## Main Commands

Set up the Step 2 environment once:

```bash
bash "/scratch/earasteh/MCICA/Step 2/run_full_motion_corrections_v2.sh" --setup
```

Recreate the environment from scratch:

```bash
bash "/scratch/earasteh/MCICA/Step 2/run_full_motion_corrections_v2.sh" --refresh-venv
```

Run a fast local debug benchmark:

```bash
bash "/scratch/earasteh/MCICA/Step 2/run_full_motion_corrections_v2.sh" --debug
```

Submit the full benchmark to Slurm:

```bash
bash "/scratch/earasteh/MCICA/Step 2/run_full_motion_corrections_v2.sh" --full --submit
```

Resume a timed-out full run:

```bash
bash "/scratch/earasteh/MCICA/Step 2/run_full_motion_corrections_v2.sh" --full --submit --resume-completed
```

Rebuild the final report and aggregate metrics from saved corrected outputs:

```bash
bash "/scratch/earasteh/MCICA/Step 2/run_full_motion_corrections_v2.sh" \
  --local \
  --rebuild-report \
  --clean-derived \
  --config "/scratch/earasteh/MCICA/Step 2/Code/configs/benchmark_v2_default.yaml" \
  --output-root "/scratch/earasteh/MCICA/Step 2/Results/current"
```

## What the Code Now Implements

### Core benchmark

- Baseline MCICA
- Amortized MCICA with current features
- Amortized MCICA with expanded features
- Flow MCICA
- Adaptive Basis MCICA static
- Adaptive Basis MCICA iterative
- Adaptive Basis MCICA direct refine
- Adaptive Basis MCICA hybrid
- corrupted and oracle controls
- FSL MCFLIRT when enabled

### Methodology and reporting upgrades already integrated

- clear dataset and preprocessing reporting for the local ds002336-based motor localizer copy
- explicit analysis-mask vs display-mask distinction
- Version 1-style low-motion reference-frame selection explanation
- synthetic activation construction and realism reporting
- synthetic motion reporting
- interpolation and resampling notes
- candidate-basis construction details
- activation-aware figures and representative subject visualizations
- oracle residual diagnostics and oracle ablation reporting
- per-subject variance-scatter diagnostics
- regression-leakage summary tables

### Expanded post hoc comparisons

The codebase now includes a new module:

`/scratch/earasteh/MCICA/Step 2/Code/expanded_comparisons.py`

This module reads already-saved Step 2 outputs and adds thesis-grounded expanded comparisons without rerunning correction methods. It generates:

- MI-over-time traces
- mean pairwise MI
- mean absolute displacement
- MAE vs interpolation floor
- voxel-to-voxel FC waterfall and KDE figures
- distance-dependent FC curves
- convergence summaries when logs exist
- subject-level QC violin plots
- cross-correlation with the mean reference
- motion-severity-stratified metrics
- signed residual maps
- runtime-quality Pareto plots
- bootstrap uncertainty ellipses
- multi-criteria ranking tables and heatmap

These outputs are written under:

- `Results/current/metrics/expanded`
- `Results/current/figures/expanded`

and selected high-signal outputs are inlined into the final report.

## Important Output Locations

### Canonical outputs

Under:

`/scratch/earasteh/MCICA/Step 2/Results/current`

key files include:

- `configs/config_resolved.json`
- `masks/*_brain_mask.nii.gz`
- `activation_ground_truth/*`
- `corrected_outputs/*.nii.gz`
- `metrics/case_metrics.csv`
- `metrics/global_summary.csv`
- `metrics/activation_preservation_summary.csv`
- `metrics/fsl_regression_leakage_summary.csv`
- `metrics/variance_scatter_summary.csv`
- `metrics/expanded/*`
- `mcica_multisubject_v2_report.tex`
- `mcica_multisubject_v2_report.pdf` when LaTeX succeeds
- `mcica_multisubject_v2_summary.json`

### Per-subject checkpoint outputs

Under:

`Results/current/sub-xp*/`

the run writes:

- `case_metrics_v2.csv`
- `activation_preservation_summary_v2.csv`
- `basis_interpretability_summary_v2.csv`
- `fsl_regression_leakage_summary_v2.csv`
- `variance_scatter_summary_v2.csv`
- `adaptive_iterative_diagnostics_v2.csv` when applicable
- `summary_v2.json`

### Synced report copies

The report is copied to:

- `Results/current/mcica_multisubject_v2_report.tex|pdf`
- `Report/mcica_multisubject_v2_report.tex|pdf`
- `Report/current/...`

### Logs

Runtime logs are under:

`/scratch/earasteh/MCICA/Step 2/Results/logs`

Typical files:

- `mcica_step2_v2_<jobid>.out`
- `mcica_step2_v2_<jobid>.err`
- `mcica_step2_v2_local_<timestamp>.out`
- `mcica_step2_v2_local_<timestamp>.err`

## Slurm Notes

The launcher submits through the same script with `sbatch`. The current default submission behavior is:

- partition: `gpubase_bygpu_b5`
- account: `def-mmckeown_gpu`
- time: `24:00:00`
- CPU: `8`
- memory: `48G`
- GPU: `1`

You can monitor jobs with:

```bash
squeue -u earasteh
```

or:

```bash
squeue -j <jobid>
```

## Known Scientific Framing

Step 2 is designed to answer a stronger question than Version 1:

> Which method removes synthetic rigid motion while preserving known task-like activation inside the brain mask?

The benchmark therefore separates:

- motion/anatomical fidelity
- activation preservation
- false activation outside the true cluster
- residual variance behavior
- regression leakage
- runtime and transform-parameter accuracy

No single metric is treated as sufficient on its own.

## Current Caveats

- the benchmark is still synthetic, even though it is built on real BOLD backgrounds
- same-run references can contain task-like signal
- some creative extensions proposed earlier remain deferred rather than fully implemented
- the expanded comparisons are report-facing post hoc analyses, not training objectives
- convergence plots depend on saved objective logs and may skip gracefully if those logs do not exist

## Folder Intent

From now on this directory should be interpreted as having:

- one canonical shell script: `run_full_motion_corrections_v2.sh`
- one canonical markdown guide: `README_v2.md`

Everything else in the folder should be treated as code, outputs, or logs rather than parallel user instructions.
