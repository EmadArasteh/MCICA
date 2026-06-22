# MCICA Synthetic Benchmark (Baseline + Modern Extensions)

This package benchmarks classical MCICA-inspired correction and modern extensions on paper-style synthetic rigid-motion corruption from:

- `/scratch/earasteh/MCICA/Data/clean_ds002336_sub-xp105_motorloc`
- `/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs` (multi-subject clean copy)

## Implemented methods

- `baseline_mcica`: strict Eq.11–13-style joint MCICA optimizer over `(W, p, lambda)` maximizing an Infomax approximation to `H(Y)-H(X)` on inverse-transform basis combinations.
- `amortized_mcica`: learned predictor for basis weights `P` (amortized optimization).
- `flow_mcica`: nonlinear flow-style unmixing objective.
- `adaptive_basis_mcica`: adaptive basis proposal + local refinement.

## Main commands

Local run:

```bash
bash /scratch/earasteh/MCICA/Code/scripts/run_all_methods.sh
```

GPU Slurm submission:

```bash
bash /scratch/earasteh/MCICA/Code/scripts/submit_all_methods_gpu.sh
```

GPU full multi-subject submission (top-level helper):

```bash
bash /scratch/earasteh/MCICA/run_full_motion_corrections.sh
```

This helper requests a GPU Slurm job by default (same style as project GPU wrappers), loops across all
`sub-xp101...sub-xp110`, and writes per-subject configs with:

- `use_gpu_if_available=true`
- `require_gpu=true`

It is resumable/idempotent:

- For each subject, it checks whether `summary.json`, `case_metrics.csv`, and `mcica_report.pdf` exist.
- It validates `case_metrics.csv` against expected methods and expected minimum rows (`n_eval_cases * n_methods`).
- If complete, that subject is skipped.
- If incomplete, only that subject is rerun.
- After subject loop, it regenerates the multi-subject extended report.
- Inside each subject run, benchmark resume is method-level: existing `(case_id, method)` metrics are reused and only missing methods/cases are computed.

Standalone extended report generation:

```bash
/scratch/earasteh/EEG_fMRI_denoising/Base\ Model/Version2/venv/bin/python \
  /scratch/earasteh/MCICA/Code/generate_multisubject_report.py \
  --results-root /scratch/earasteh/MCICA/Results/full_multisub_20260407_131018 \
  --compile-pdf
```

Outputs are written to `/scratch/earasteh/MCICA/Results/benchmark_<timestamp>/` and include:

- `case_metrics.csv`
- `summary.json`
- `figures/*.png`
- `figures/data_structure.txt`
- `figures/slice_comparison_case_000.png`
- `figures/slice_error_case_000.png`
- `mcica_report.tex`
- `mcica_report.pdf`

## Paper-style synthetic protocol now used

- Reference ensemble is selected by Appendix-B style principal-axes discrepancy:
  - pairwise mean coordinate displacement after principal-axes prealignment,
  - medoid timepoint + nearest neighbors (total `k_ref=10`).
- Synthetic corruption uses known rigid transforms with paper-like motion scale:
  - Euler-angle corruption sampled from `{-2,-1,0,1,2}` degrees,
  - small random translations (up to about `0.25` voxel, clipped by config ranges).
- Basis construction uses principal-axes gross prealignment to reference mean and one-step composed transforms:
  - full regime: rotations on `{-2,-1,0,1,2}` per axis + two random shifted versions per rotation (paper analogue of 375 pool),
  - small-motion regime (`<0.1` voxel mean discrepancy): `{-0.5,0,0.5}` + one shifted version (paper analogue of 54 pool),
  - final basis count is set by config (`n_basis`, default 100).

Multi-subject root outputs additionally include:

- `figures_multisub/figure1_pipeline.png ... figure6_best_method_counts.png`
- `mcica_multisubject_extended_summary.json`
- `mcica_multisubject_extended_report.tex`
- `mcica_multisubject_extended_report.pdf`
