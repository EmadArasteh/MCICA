# MCICA

> Documentation mirrored from `Phase1_Extended MCICA/Step5_Combined/README.md` for GitHub display.

---

# Step5 Combined MCICA

Combines and extends Step3 (real fMRI) and Step4 (BrainWeb synthetic) MCICA analyses with a unified pipeline, basis/PCA sweep, paired figures, report, and paper.

## Inputs (read-only)

| Source | Path |
|--------|------|
| Step3 | `/scratch/earasteh/MCICA/Step3` |
| Step4 | `/scratch/earasteh/MCICA/Step4_Syntehtic` |
| Real data | `/scratch/earasteh/MCICA/Data/clean_ds002336_motorloc_allsubs` (10 subjects) |
| Synthetic data | `/scratch/earasteh/MCICA/Data/BrainWeb/generated/brainweb_synthetic_motorloc_allsubs` (10 subjects) |

See `INSPECTION_NOTES.md` for empirical method selection and Figure-30 identification.

## Methods included

1. **Baseline MCICA** (Liao PCA/eigenbasis) — deployable  
2. **Flow MCICA** (Liao PCA) — deployable; failures logged, not faked  
3. **Adaptive Direct Refine** (Liao seed) — selected best adaptive method — deployable  
4. **Amortized MCICA** — **not included** (code exists in `mcica` but not in Liao pipeline; requires retraining)

Comparators (non-deployable): corrupted input, oracle inverse motion.

## Run smoke test (required before full run)

```bash
PROFILE=smoke bash /scratch/earasteh/MCICA/Step5_Combined/run_step5_combined.sh
```

## Run full analysis

```bash
bash /scratch/earasteh/MCICA/Step5_Combined/run_step5_combined.sh
```

Or SLURM (benchmark array over 20 subjects):

```bash
sbatch /scratch/earasteh/MCICA/Step5_Combined/submit_step5_combined.sbatch
```

Sweep array (example: pool=375, pca=100):

```bash
POOL_SIZE=375 PCA_K=100 SWEEP_MODE=1 sbatch /scratch/earasteh/MCICA/Step5_Combined/submit_step5_combined.sbatch
```

## Outputs

| Path | Contents |
|------|----------|
| `Results/` | Per-subject metrics CSV/JSON |
| `Figures/` | Paired real/synthetic figures |
| `Report/` | Combined report (MD + PDF) |
| `Paper/` | ~4-page LaTeX paper |
| `logs/` | Timestamped run logs |

## Scientific conclusion (conditional)

When Step5 full-profile results are available, adaptive direct refine (Liao seed) is expected to outperform baseline Liao PCA on FC preservation and image fidelity on both datasets, while basis/PCA sweeps show deployable baseline MCICA does not reach the adaptive reference line. **Verify against `Results/aggregated/` before citing numbers.**

## Provenance

Every result file gets a `.provenance.json` sidecar. Smoke tests assert outputs are not symlinks/copies of Step3/Step4 results.
