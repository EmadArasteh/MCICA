# Liao-faithful Baseline MCICA Repair

Timestamp: 20260521_162556

## Purpose

This branch adds `baseline_mcica_liao` beside the historical `baseline_mcica` to test whether the older baseline was underpowered/non-paper-faithful. It preserves the current integrated results and does not rerun Figure 75 high-motion stress.

## Main outputs

- Audit: `Results/integrated_final/documentation/liao_baseline_code_audit.md`
- New method: `Code/mcica/methods/baseline_mcica_liao.py`
- Tests: `Code/tests/test_baseline_mcica_liao.py`
- Oracle-LMS script: `Code/scripts/diagnostic_oracle_lms.py`
- Diagnostic sweeps: `metrics/*sweep*.csv`, `figures/*sweep*.png`
- Extended basis ablation: `extended_method_basis_ablation/metrics/extended_method_basis_ablation.csv`
- Smoke benchmark: `smoke/metrics/case_metrics.csv`
- Report MD: `/scratch/earasteh/MCICA/Step 2/Report/MCICA_Step2_liao_faithful_baseline_repair_20260521_162556.md`
- Report TEX: `/scratch/earasteh/MCICA/Step 2/Report/MCICA_Step2_liao_faithful_baseline_repair_20260521_162556.tex`
- Report PDF: `/scratch/earasteh/MCICA/Step 2/Report/MCICA_Step2_liao_faithful_baseline_repair_20260521_162556.pdf`

## Commands run

```bash
PYTHONPATH=Code .venv/bin/python -m pytest Code/tests/test_baseline_mcica_liao.py -q
PYTHONPATH=Code .venv/bin/python -u Code/scripts/diagnostic_oracle_lms.py --output-root "/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556"
PYTHONPATH=Code .venv/bin/python -u Code/scripts/run_liao_diagnostic_sweeps.py --output-root "/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556"
PYTHONPATH=Code .venv/bin/python -u Code/scripts/run_liao_extended_basis_ablation.py --output-root "/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556/extended_method_basis_ablation"
PYTHONPATH=Code .venv/bin/python -u Code/run_benchmark_v2.py --config "/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556/configs/liao_smoke_sub-xp105_fast.json" --output-root "/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556/smoke" --no-fsl --no-compile-pdf
PYTHONPATH=Code .venv/bin/python -m pytest Code/tests/test_step2_v2_core.py Code/tests/test_improvement_v6_metrics.py Code/tests/test_expanded_comparisons.py Code/tests/test_report_and_checkpoint_regressions.py -q
LOG_DIR="/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556/logs" SBATCH_TIME=24:00:00 SBATCH_CPUS=8 SBATCH_MEM=48G bash run_full_motion_corrections_v2.sh --submit --config "/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556/configs/liao_full_low_motion.json" --output-root "/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556/full" --enable-fsl --no-compile-pdf --resume-completed
PYTHONPATH=Code .venv/bin/python -u Code/scripts/build_liao_repair_report.py --result-root "/scratch/earasteh/MCICA/Step 2/Results/integrated_final/liao_faithful_baseline_repair_20260521_162556"
```

## Slurm full run

Submitted full 10-subject low-motion rerun as Slurm job `40912209`. The scheduler currently reports the job as queued/pending at the time this README was written.

## Smoke benchmark finding

The fast `sub-xp105` smoke run completed. In this two-timepoint smoke, `baseline_mcica_liao` improved SSIM/PSNR/MSE over historical `baseline_mcica` and corrupted input, while oracle remained best and Adaptive Direct Refine remained slightly stronger than Liao on SSIM. This supports the hypothesis that the historical baseline was underpowered/non-paper-faithful, but the full Slurm rerun is needed for final subject-level conclusions.

## Caveats

- The extended-method basis ablation is a synthetic smoke diagnostic, not a final benchmark.
- `oracle_included_diagnostic` and activation-aware variants are synthetic-only diagnostics and not deployable.
- Low-motion benchmark results should not be pooled with Figure 75 moderate/high-motion stress-test results.
