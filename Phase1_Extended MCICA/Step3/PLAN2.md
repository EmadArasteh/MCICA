# MCICA Step3 One-Subject Liao Rebuild Plan

## Summary
Build Step3 as an independent one-subject experiment rooted at `/scratch/earasteh/MCICA/Step3`, using `sub-xp101` by default and raw data only from `/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs`. Copy Step2 code and launchers excluding old results, then refactor labels, basis construction, diagnostics, benchmark, audit, and report generation so the final PDF directly answers whether Liao dense PCA/eigenimages beat known-transform cubic inverse interpolation globally, locally, or only in non-deployable LMS diagnostics.

Key discovered facts: Step3 currently contains only the paper/debug stub; Step2 already has partial Liao baseline code, adaptive/flow/amortized/DRB modules, `run_benchmark_v2.py`, and launchers. `sub-xp101` data are available with shape `(106, 106, 32, 163)`. Step2’s Liao implementation is useful but needs separation into a real `mcica/liao_basis.py`, one-subject fMRI diagnostics, unambiguous labels, and report logic.

## Key Changes
- Create Step3 structure: `Code`, `configs`, `scripts`, `Results`, `Report`, `documentation`; copy Step2 `Code/` with `rsync` exclusions for results/cache/venv artifacts, then adapt only inside Step3.
- Add `mcica/liao_basis.py` with named configs `liao_full_375_pca100` and `liao_small_54_pca20`, dense transform-pool builders, one-step transform composition using existing homogeneous transform helpers, PCA/eigenimage construction, LMS-to-truth diagnostic, MCICA/Infomax weighting on PCA basis, metadata, objective trace export, and oracle-candidate diagnostic support.
- Replace ambiguous labels everywhere:
  - `baseline_mcica_legacy`: `Baseline MCICA (legacy Step2 raw basis)`
  - `baseline_mcica_liao_pca`: `Baseline MCICA (Liao PCA/eigenbasis)`
  - never emit plain “Baseline MCICA” in Step3 figures/tables.
- Implement `Code/scripts/run_liao_fig10_fig11_diagnostics.py` for one selected low-motion reference frame:
  - translation sweep `[-1.25..1.25]`, rotation sweep `[-6..6]`;
  - curves for movement, oracle linear/cubic/quintic inverse, LMS/PCA, and MCICA/PCA when feasible;
  - PCA component sweep `k=[5,10,20,32,50,64,100,150,200]`, capped by pool rank;
  - voxel-index signed/absolute error plots, boundary/interior “better than oracle” percentages, better-than-oracle histogram/map, and oracle-candidate inclusion diagnostic.
- Implement `mcica/methods/baseline_mcica_liao.py` as the Step3 deployable Liao PCA baseline using unit-L2 `p`, 10 reference frames selected by principal-axis discrepancy, 10 ICA components by default, objective traces, basis metadata, and corrected NIfTI output.
- Implement `Code/scripts/run_step3_one_subject_benchmark.py` by adapting Step2 benchmark logic for one subject and explicit variants:
  - run: corrupted input, oracle inverse motion, legacy baseline, Liao PCA baseline, flow legacy/Liao, adaptive static legacy/Liao, direct refine legacy/Liao seed, hybrid legacy/Liao seed, FSL MCFLIRT if available;
  - amortized current/expanded remain legacy unless retrained; Liao amortized is documented as requiring retraining;
  - DRB runs as `drb_legacy` and `drb_liao_seed` only if runtime-safe, otherwise marked deferred in `RUN_LIMITATIONS.md`.
- Add `documentation/extended_methods_liao_basis_audit.md` with the required method table and matching machine-readable audit CSV used for Figure M5.
- Implement `Code/scripts/generate_step3_liao_report.py` to generate timestamped and latest `.md`, `.tex`, and `.pdf`; include L1-L7 and M1-M6 in the required order, with cautious language around “better than oracle” meaning lower voxel-intensity interpolation error, not better physical motion knowledge.
- Add launchers:
  - `scripts/run_step3_liao_one_subject.sh` with timestamped `Results/liao_one_subject_<timestamp>`, Step3 `PYTHONPATH`, Step2-compatible or Step3-local Python env, logs, diagnostics, benchmark, report generation.
  - `scripts/submit_step3_liao_one_subject.sbatch` with 24h, 64G, 8 CPUs, optional GPU/FSL module loading.

## Runtime Defaults
- Main diagnostics use `liao_full_375_pca100`, interpolation order 3, unit-L2 constraint, full brain mask where feasible.
- MCICA/PCA diagnostic default: `joint_steps=600`; if runtime exceeds limits, reduce only MCICA steps/voxel budget first and log in `RUN_LIMITATIONS.md`; never drop LMS/PCA Fig. 10, PCA sweep, or Fig. 11 diagnostics.
- Benchmark default uses `n_timepoints=6` for one subject to keep FC/activation summaries meaningful; FC plots are labeled exploratory and omitted or marked not meaningful if too few frames survive.

## Required Outputs
Successful run must produce the requested acceptance files, especially:
- `metrics/liao_fig10_translation_sweep.csv`
- `metrics/liao_fig10_rotation_sweep.csv`
- `metrics/liao_pca_component_sweep.csv`
- `metrics/liao_fig11_voxel_error_summary.csv`
- `metrics/oracle_candidate_inclusion.csv`
- `metrics/one_subject_method_summary.csv`
- required Liao figures including Fig. 10/11-style plots and better-than-oracle histogram
- `Report/latest_step3_liao_report.pdf`

## Test Plan
- Add focused tests for transform-pool sizes, PCA metadata, unit-L2 projection, LMS reconstruction shape/metrics, no truth leakage unless oracle-candidate flag is set, and no ambiguous baseline labels in report outputs.
- Run Step3 smoke diagnostics on small config, then full one-subject launcher.
- Validate all acceptance paths exist, CSVs are non-empty, objective traces are saved, report compiles with `pdflatex`, and Step2 `Results/` remains untouched.

## Assumptions
- Default subject is `sub-xp101`.
- Data root argument `/scratch/earasteh/MCICA/Data` resolves internally to `clean_ds002336_motorloc_allsubs`.
- Use the Step2 virtualenv initially if Step3-local env is absent; execution can later create a Step3 env from copied requirements.
- FSL MCFLIRT is included only when `mcflirt` is available after module loading; otherwise it is logged as unavailable, not silently faked.
