# Step7 Adaptive Dynamic MCICA Feasibility Check

This folder was regenerated from scratch using the saved Step5/Step6 full `real` subject bundle, not a newly generated series.

## Provenance And Scope

- Source full subject directory: `/scratch/earasteh/MCICA/Step6_Combined_all adaptive/Results/full/real/sub-xp101`
- Existing Step6-style saved outputs loaded directly: corrupted input, baseline MCICA, flow MCICA, adaptive direct refine, and oracle inverse motion.
- Step6 reference figures copied: 6
- Dataset: `real`
- Subject: `sub-xp101`
- Time indices: `0,32,65,97,130,162`
- Exact command:

```bash
'/scratch/earasteh/MCICA/Step 2/.venv/bin/python' Code/run_step7_one_synthetic_subject.py --dataset real --subject sub-xp101 --time-indices step6_subset --seed-match-voxels 4000 --direct-match-voxels 4000 --direct-recovery-maxiter 12 --quadratic-voxels 3000 --fc-voxels 1200 --fc-pairs 30000 --irls-iterations 5
```

## Motion-Structure Gate

The saved Step5/6 synthetic motion has mean absolute lag-1 autocorrelation `0.28992166760204` on the selected frames and `0.03645780914289745` on the full saved run.

The saved Step5/6 motion is effectively per-frame i.i.d.; temporal smoothing has no genuine temporal trajectory to exploit here. These Step7 numbers therefore test plumbing and output generation only, not efficacy.

## Methods

- A fixed-weight trajectory smoothing: recovered adaptive-direct seed plus local reference-loss quadratic terms and Huber velocity/acceleration penalties.
- B confidence-adaptive weights: same as A, but deterministic temporal weights from min-max normalized seed reference loss.
- C MCICA candidate-pool dynamic: raw Liao candidate transform seed recovered by matching the saved baseline MCICA corrected frame, then the same temporal smoother is applied.
- lambda=0 control: the saved adaptive-direct corrected output, included as the pure seed control.

## Interpretation Gates

- Cubic interpolation floor is represented by the non-deployable saved oracle inverse-motion comparator.
- Adaptive Direct Refine is the deployable comparator loaded from Step6 saved outputs.
- B diagnostic `corr(q_t, true motion magnitude)` = `0.5128781079177556`.

## Outputs

- Corrected NIfTI outputs: `/scratch/earasteh/MCICA/Step7_new_methods_check/Results/real/sub-xp101/corrected`
- Metrics CSVs: `/scratch/earasteh/MCICA/Step7_new_methods_check/Results/real/sub-xp101/metrics`
- Trajectory CSV: `/scratch/earasteh/MCICA/Step7_new_methods_check/Results/real/sub-xp101/trajectories/step7_trajectories.csv`
- Step7 figures: `/scratch/earasteh/MCICA/Step7_new_methods_check/Figures/step7_dynamic_comparison_real_sub-xp101`
- Config JSON: `/scratch/earasteh/MCICA/Step7_new_methods_check/Results/real/sub-xp101/metrics/step7_run_config.json`

## Limitations

This is still a one-subject feasibility test. The `real` label follows Step6: for real data this means a real BOLD base with the saved Step5/6 imposed activation/corruption bundle used for evaluation. Since the saved Step5/6 imposed motion is effectively i.i.d., dynamic smoothing should not be interpreted as an efficacy result. C remains exploratory because the PCA/eigenbasis MCICA family is the weaker deployable family from the earlier report.

## Status

- A: completed
- B: completed
- C: completed
