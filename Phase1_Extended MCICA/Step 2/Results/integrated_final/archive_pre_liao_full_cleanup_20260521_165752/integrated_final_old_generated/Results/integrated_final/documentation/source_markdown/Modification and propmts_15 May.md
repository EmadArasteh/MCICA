# Codex Prompt: ImprovementV6 for MCICA Step 2 v2 Benchmark

You are working in the MCICA Step 2 v2 benchmark codebase. The latest report is:

`/scratch/earasteh/MCICA/Step 2/Results/current`

and the report PDF/LaTeX are written under:

`/scratch/earasteh/MCICA/Step 2/Report`

The current report is:

`mcica_multisubject_v2_report_20260515_120332.pdf`

The goal is to create an **ImprovementV6** run and report that does two things:

1. Add the missing comparison/evaluation criteria inspired by Yu 2019 UBC thesis, especially the criteria that evaluate whether a method is feasible and stable, not only whether SSIM is high.
2. Improve or fairly re-test at least one method whose current result is weak or not fully plausible, especially FSL MCFLIRT and Adaptive Direct Refine / Adaptive Iterative.

Do not delete the current report structure. Add new results, new figures, new tables, and new interpretation sections. Preserve the existing activation-aware analysis, brain mask restriction, activation preservation metrics, regression leakage metrics, variance scatter, and method comparison tables.

---

## A. First audit the existing code and outputs

Before changing anything, locate the current runner, report builder, method implementations, and output folders.

Find and inspect files related to:

- `rebuild_v2_report.py`
- Step 2 runner script
- `config_resolved.json`
- method implementations for:
  - baseline MCICA
  - amortized current / expanded
  - flow MCICA
  - adaptive static
  - adaptive iterative
  - adaptive direct refine
  - adaptive hybrid
  - FSL MCFLIRT wrapper
- files under:
  - `metrics/`
  - `metrics/expanded/`
  - `figures/`
  - `figures/expanded/`
  - `corrected_outputs/`
  - `activation_ground_truth/`
  - `masks/`

Create a short audit file:

`/scratch/earasteh/MCICA/Step 2/Results/current/IMPROVEMENTV6_AUDIT.md`

In that audit, list:

- which thesis-style figures already exist on disk,
- which ones are in the PDF report body,
- which ones are missing completely,
- which metrics are available in CSV,
- which metrics need to be newly computed.

---

## B. Add thesis-style comparison criteria to the main report

Yu 2019 evaluated McIVA using several criteria beyond simple image similarity. Add equivalent MCICA Step 2 v2 figures and tables.

### B1. Mutual information over time

Add an aggregate MI-over-time figure, analogous to thesis Figure 4-1.

For each subject and method:

- Choose the same reference frame convention consistently:
  - preferably first clean benchmark frame, and also mean reference `R_mean` as sensitivity check.
- Compute:
  - `MI(v_method[t], v_reference)` for every benchmark frame `t`.
- Use the brain analysis mask `Omega`.
- Use the same histogram/binning across methods for fair MI estimation.
- Plot:
  - x-axis: time in seconds or frame/TR index.
  - y-axis: mutual information.
  - one curve per method.
  - mean ± SEM across subjects.

Save:

- `metrics/expanded/mi_over_time_by_subject_method.csv`
- `figures/expanded/mi_over_time_mean_sem.png`

Add the figure to the main report, not only the supplement.

Interpretation paragraph:

- If correction is meaningful, MI should increase relative to corrupted input.
- If MI is flat or worsens, say the method is improving SSIM by smoothing/local intensity effects rather than restoring temporal coherence.
- Be careful: in this synthetic benchmark motion is framewise and not necessarily cumulative, so MI-over-time may not decline like the thesis. Explain that difference honestly.

---

### B2. Mean pairwise MI bar chart

Add an aggregate mean pairwise MI figure, analogous to thesis Figure 4-2.

For each subject and method:

- Compute MI for all frame pairs or a fixed random subset if full all-pairs is too expensive.
- Use identical sampled pairs across methods.
- Report mean ± bootstrap 95% CI across subjects.
- Include corrupted, oracle, baseline, amortized current, amortized expanded, flow, adaptive static, adaptive direct refine, adaptive iterative, adaptive hybrid, FSL, and any new V6 methods.

Save:

- `metrics/expanded/mean_pairwise_mi_v6.csv`
- `figures/expanded/mean_pairwise_mi_v6.png`

Add to report with interpretation.

---

### B3. Six-parameter motion trace plots

Add motion-trace figures analogous to thesis Figures 4-6, 4-7, and 5-2.

For a representative subject, preferably `sub-xp101` or the subject with median corrupted SSIM:

Plot six traces:

- tx
- ty
- tz
- rx
- ry
- rz

For each trace show:

- true injected forward motion,
- oracle residual motion = zero line,
- estimated or inferred residual motion for:
  - baseline MCICA,
  - adaptive direct refine,
  - adaptive hybrid,
  - FSL MCFLIRT,
  - adaptive iterative if available.

If a method does not save transforms, add a note and either:

- skip its transform trace, or
- estimate residual using post-hoc rigid registration to `R_mean`, clearly labeled as “post-hoc estimated residual,” not the method’s own transform.

Save:

- `metrics/expanded/motion_trace_residuals_v6.csv`
- `figures/expanded/motion_trace_sub-xp101_v6.png`

Add to report.

---

### B4. Interpolation-floor MAE comparison

The thesis Figure 4-4 is very important: it compares interpolation-only inverse transform error against McIVA error.

Your benchmark already has oracle, corrupted, and corrected outputs, so implement a clean equivalent:

For each subject/frame:

- `MAE_corrupted = mean(|v_corr - v_true| over Omega)`
- `MAE_oracle = mean(|v_oracle - v_true| over Omega)`  
  This is the interpolation floor.
- `MAE_method = mean(|v_method - v_true| over Omega)`

Plot:

1. Frame-level scatter:
   - x-axis: oracle MAE / interpolation floor
   - y-axis: method MAE
   - separate color/marker per method.
   - include identity line.
2. Mean bar/table:
   - mean MAE by method,
   - ratio to oracle floor: `MAE_method / MAE_oracle`.

Save:

- `metrics/expanded/mae_interpolation_floor_v6.csv`
- `figures/expanded/mae_vs_interpolation_floor_scatter_v6.png`
- `figures/expanded/mae_ratio_to_oracle_floor_v6.png`

Add to main report.

Interpretation:

- A method close to oracle floor is plausibly doing real motion inversion.
- A method much above oracle floor is not competitive.
- Do not claim any practical method is “better than oracle”; if MAE is sometimes below oracle in individual frames, describe it as basis/interpolation averaging producing lower voxelwise error under this metric, not physically superior motion recovery.

---

### B5. Distance-dependent ROI functional connectivity curve

Add a distance-binned ROI FC curve analogous to thesis Figure 4-9.

This is currently missing or not clearly included in the main report.

Implementation:

- Use an atlas or simple ROI parcellation already available in the pipeline.
- If no atlas is available, create a reproducible grid/parcel set within the brain mask and state it clearly.
- Extract mean time series per ROI for each method.
- Compute ROI-to-ROI Pearson correlation.
- Compute Euclidean distance between ROI centers in voxel or mm units.
- Bin distances, e.g. 0–20 mm, 20–40 mm, 40–60 mm, 60–80 mm, >80 mm, or voxel-equivalent bins.
- Plot mean absolute or signed FC by distance bin for each method.

Save:

- `metrics/expanded/distance_binned_fc_v6.csv`
- `figures/expanded/distance_binned_fc_v6.png`

Add to report.

Important interpretation:

- The current synthetic motion regime is mild: translations are around ±0.25 voxels. This may not create strong FC inflation.
- If all methods look similar, do not call it method failure. State that the benchmark is underpowered for FC-cleaning claims under low-motion simulation.
- This motivates the high-motion stress test in Section E.

---

### B6. Subject-level QC violin plots

Add violin plots analogous to thesis Figures 5-8 and 5-9.

Compute per subject and method:

- `ValidScans`: fraction of frames with masked SSIM > 0.85. Also compute >0.90 as sensitivity.
- `MaxMotion`: maximum injected translation L2 or estimated residual L2.
- `MeanMotion`: mean injected translation L2 or estimated residual L2.
- `MaxGSChange`: maximum absolute frame-to-frame change in global signal inside brain mask.
- `MeanGSChange`: mean absolute frame-to-frame global signal change.
- optional: mean DVARS inside Omega.

Plot:

- one violin/box/strip panel per QC metric,
- x-axis method,
- y-axis QC value,
- points = subjects.

Save:

- `metrics/expanded/subject_qc_v6.csv`
- `figures/expanded/subject_qc_violins_v6.png`

Add to report.

Interpretation:

- This should expose method instability across subjects.
- Pay special attention to adaptive iterative, because current results suggest it may be unstable rather than simply weak on average.

---

### B7. Convergence curves and outlier/failure diagnostics

The thesis used convergence behavior and failure to converge as evidence for detecting unrecoverable corrupted volumes.

Enable objective logging:

```python
save_obj_log = True
```

Add objective logging for:

- baseline MCICA:
  - save `J_MCICA` or total objective per step,
  - save `p_entropy`,
  - save best full-mask MSE/correlation every evaluation interval.
- adaptive static:
  - save coarse candidate score distribution,
  - local candidate score distribution.
- adaptive iterative:
  - save best score per round,
  - elite mean/covariance per round,
  - distance of best candidate to true inverse if available.
- adaptive direct refine:
  - save Powell objective trajectory if accessible,
  - save final convergence status and number of function evaluations.

Generate figures:

1. `figures/expanded/convergence_baseline_mcica_v6.png`
2. `figures/expanded/convergence_adaptive_iterative_v6.png`
3. `figures/expanded/convergence_adaptive_direct_v6.png`
4. `figures/expanded/objective_failure_flags_v6.png`

Create a failure flag table:

- objective did not improve,
- p entropy too high,
- final SSIM below corrupted input,
- transform estimate outside plausible bound,
- convergence failed or max iterations reached.

Save:

- `metrics/expanded/convergence_logs_summary_v6.csv`
- `metrics/expanded/failure_flags_v6.csv`

Add these to the main report.

Interpretation:

- For baseline MCICA, show whether unstable objective explains weak performance.
- For adaptive iterative, show whether CEM sampling drifts or diverges.
- Do not overclaim; use these as diagnostic evidence.

---

### B8. Reference-count sweep

The thesis explicitly investigated the number of reference volumes. Add a small reference-count sensitivity analysis.

Run at least for these methods:

- baseline MCICA,
- adaptive direct refine,
- adaptive hybrid,
- FSL with explicit reference if implemented.

Use:

```text
K = [5, 10, 20, 30]
```

If K=30 is too expensive, use `[5, 10, 20]`.

For each K:

- recompute reference set by medoid-neighbour logic,
- rerun selected methods on the same frames,
- compute SSIM, PSNR, MAE, rhoC, AttenC, FNm, runtime.

Save:

- `metrics/expanded/reference_count_sweep_v6.csv`
- `figures/expanded/reference_count_sweep_v6.png`

Add a short subsection:

“Reference count sensitivity: does using more reference frames stabilize MCICA-family methods?”

---

## C. Fix FSL MCFLIRT fairness

The current report runs:

```bash
mcflirt -in <input> -out <output> -cost normcorr -plots -mats
```

with no explicit reference volume. This is not fair because MCFLIRT uses its internal default reference, while MCICA methods use a selected low-motion reference ensemble.

Implement two new FSL variants:

### C1. FSL MCFLIRT explicit reference

Create a mean-reference NIfTI:

```text
R_mean = mean(selected K clean reference frames)
```

Save it per subject:

```text
references/<subject>_R_mean.nii.gz
```

Run:

```bash
mcflirt -in <input_corrupted_4d.nii.gz> \
        -out <output_fsl_refmean.nii.gz> \
        -reffile <subject_R_mean.nii.gz> \
        -cost normcorr \
        -plots \
        -mats
```

Check the exact FSL syntax. If the installed FSL version expects `-reffile` rather than `-refvol`, use `-reffile`. Log the exact command in the report.

### C2. FSL MCFLIRT explicit reference + sinc final interpolation

Run:

```bash
mcflirt -in <input_corrupted_4d.nii.gz> \
        -out <output_fsl_refmean_sinc.nii.gz> \
        -reffile <subject_R_mean.nii.gz> \
        -cost normcorr \
        -plots \
        -mats \
        -sinc_final
```

If `-sinc_final` is unavailable in the installed FSL, catch the error and report that variant as unavailable.

Add methods to tables as:

- `FSL MCFLIRT default`
- `FSL MCFLIRT refmean`
- `FSL MCFLIRT refmean+sinc`

Save exact FSL command logs:

- `metrics/expanded/fsl_commands_v6.txt`
- `metrics/expanded/fsl_variant_summary_v6.csv`

Interpretation:

- If FSL improves with explicit reference, revise the report narrative: the previous FSL result was partly a reference-choice fairness issue.
- If FSL remains poor, then the criticism is stronger, but still state interpolation/reference caveats.

---

## D. Improve at least one MCICA-family method

Implement one defensible method improvement, not just more plots.

The safest target is **Adaptive Direct Refine V2**, because current direct refine is already strong in SSIM but still has a gap in activation-map recovery.

Current direct refine objective:

```text
L(theta) = MSE_Omega(T(theta) v_corr, R_mean)
```

This is very good for anatomy but may suppress or distort activation because it optimizes against a reference that does not explicitly protect task activation.

Add new variants:

### D1. Adaptive Direct Refine V2: MSE + NCC

Add an objective:

```text
score(theta) =
    - MSE_Omega(T(theta) v_corr, R_mean)
    + alpha * NCC_Omega(T(theta) v_corr, R_mean)
```

or equivalently minimize:

```text
loss(theta) =
    MSE_Omega(T(theta) v_corr, R_mean)
    - alpha * NCC_Omega(T(theta) v_corr, R_mean)
```

Sweep:

```text
alpha = [0.0, 0.05, 0.1, 0.2]
```

The alpha=0 case should reproduce current direct refine.

### D2. Adaptive Direct Refine V2: MI objective

Add MI as an alternative robust objective:

```text
loss(theta) = - MI_Omega(T(theta) v_corr, R_mean)
```

or combined:

```text
loss(theta) =
    MSE_Omega(T(theta) v_corr, R_mean)
    - beta * MI_Omega(T(theta) v_corr, R_mean)
```

Sweep:

```text
beta = [0.01, 0.05, 0.1]
```

Use stable histogram-based MI with fixed bins and mask.

### D3. Optional activation-aware penalty

If the activation cluster mask `C` is available during optimization, add a weak preservation term:

```text
loss(theta) =
    MSE_Omega(T(theta) v_corr, R_mean)
    - alpha * NCC_Omega(T(theta) v_corr, R_mean)
    - gamma * NCC_C(T(theta) v_corr, v_corr)
```

Sweep:

```text
gamma = [0.0, 0.02, 0.05]
```

Purpose:

- Do not allow geometric correction to excessively disrupt the activation cluster.
- This is a synthetic benchmark where C is known, so label it clearly as “activation-aware synthetic upper diagnostic,” not a real-data deployable method.

Report these variants as:

- `Adaptive Direct Refine`
- `Adaptive Direct Refine V2 NCC`
- `Adaptive Direct Refine V2 MI`
- `Adaptive Direct Refine V2 activation-aware diagnostic`

Select the best V2 by a multi-criterion score:

```text
score =
    rank(SSIM) +
    rank(-MAE) +
    rank(rhoC) +
    rank(-abs(AttenC - 1)) +
    rank(-FNm) +
    rank(-runtime_penalty)
```

Do not choose only by SSIM.

Save:

- `metrics/expanded/adaptive_direct_v2_sweep.csv`
- `figures/expanded/adaptive_direct_v2_tradeoff.png`
- `figures/expanded/adaptive_direct_v2_beta_maps.png`

Add to report.

Important interpretation:

- If V2 improves rhoC/FNm without losing much SSIM, present it as the new best practical method.
- If V2 does not improve activation preservation, say direct refine is already near the interpolation/anatomy limit and activation gap is likely dominated by interpolation/background/sparse beta effects.

---

## E. Add high-motion stress-test regime

The current synthetic motion is too mild for FC-based criteria. Add at least one new high-motion condition.

Keep the current low-motion condition unchanged for continuity.

Add:

```text
motion_regime = low:
    translation range = [-0.25, 0.25] vox
    rotation choices = [-2, -1, 0, 1, 2] deg

motion_regime = high:
    translation range = [-1.5, 1.5] vox
    rotation choices = [-4, -2, 0, 2, 4] deg
```

Optional medium regime:

```text
motion_regime = medium:
    translation range = [-0.75, 0.75] vox
    rotation choices = [-3, -1.5, 0, 1.5, 3] deg
```

Run full metrics for at least:

- corrupted,
- oracle,
- baseline MCICA,
- adaptive direct refine,
- adaptive direct refine V2 best,
- adaptive hybrid,
- FSL default,
- FSL refmean.

If compute is too expensive, do the high-motion regime on 3 representative subjects first:

- one low baseline noise subject,
- one median subject,
- one difficult subject.

But prefer all 10 subjects if feasible.

Save outputs under separate folders:

```text
Results/current_low_motion/
Results/current_high_motion/
```

or include a `motion_regime` column in every CSV.

Add report section:

```text
High-motion stress test: can methods reproduce thesis-style FC cleaning?
```

Key interpretation:

- Low-motion regime tests activation preservation under subtle motion.
- High-motion regime tests whether FC inflation appears and whether methods reduce it.
- Do not mix low/high regimes without labeling.

---

## F. Repair or deprecate Adaptive Iterative

Current adaptive iterative is not plausible: it has SSIM below corrupted input and very high runtime.

Implement one repaired variant and clearly mark the old one as unstable.

### F1. Adaptive Iterative V2

Change:

```text
rounds: 3 -> 2
candidates_per_round: 18 -> 32
n_elite: 5 -> 10
covariance: full -> diagonal
seed: principal-axes -> adaptive-static best solution
hard bounds: clip each sampled candidate within plausible transform range
```

Add:

- per-round candidate cloud diagnostics,
- distance to true inverse if available,
- best objective per round,
- final SSIM/MAE/rhoC/AttenC/FNm.

Save:

- `metrics/expanded/adaptive_iterative_v2_summary.csv`
- `figures/expanded/adaptive_iterative_v2_ancestry.png`

Interpretation:

- If V2 still fails, deprecate standalone iterative and state that hybrid/direct refine should replace it.
- If V2 improves, keep it as a repaired variant but compare against direct refine on runtime and activation metrics.

---

## G. Optional: Motion-aware amortized MCICA

If time allows, add a lightweight “amortized motion-aware” variant.

The current amortized features are mostly intensity statistics. Add features that directly encode motion:

- Sobel gradient magnitude of `v_corr`.
- Sobel gradient magnitude of `R_mean`.
- difference image: `v_corr - R_mean`.
- phase-correlation translation estimate.
- principal-axes 6-DoF coarse estimate.
- normalized cross-correlation score around small shifts.

Two variants:

1. `amortized_motionaware_weights`: still predicts basis weights p.
2. `amortized_motionaware_6dof`: predicts direct inverse transform parameters.

Training target:

- Use oracle inverse parameters for supervised 6-DoF regression when available.
- Use reconstruction loss to `v_true` and/or `R_mean`.
- Keep train/test split subject-aware to avoid leakage.

Report as exploratory only.

---

## H. Report updates

Update the LaTeX/PDF report automatically.

Add a new main section:

```text
8 Thesis-Grounded Feasibility and Stability Evaluation
```

Subsections:

```text
8.1 Why thesis-style criteria are needed
8.2 Mutual information over time
8.3 Mean pairwise mutual information
8.4 Motion traces and residual parameter recovery
8.5 Interpolation-floor MAE
8.6 Distance-dependent functional connectivity
8.7 Subject-level QC stability
8.8 Convergence and outlier/failure diagnostics
8.9 Reference-count sensitivity
8.10 High-motion stress test
8.11 Method repair: FSL reference fairness and Adaptive Direct Refine V2
```

Add a final revised conclusions section:

```text
Conclusions after ImprovementV6
```

Include:

- which results remain robust,
- which weak results were due to unfair comparison or mild simulation,
- whether Adaptive Direct Refine V2 improves activation preservation,
- whether FSL improves when given explicit reference,
- whether high-motion simulation reveals FC inflation/cleaning,
- whether adaptive iterative should be deprecated.

---

## I. Statistical summaries

For every new figure/table, include:

- mean ± SD across subjects,
- bootstrap 95% CI across subjects when possible,
- paired subject-level delta vs corrupted input,
- paired subject-level delta vs baseline MCICA,
- paired subject-level delta vs adaptive direct refine for V2 methods.

Do not overclaim p-values if n=10 is too small. Use cautious wording.

---

## J. Safety checks and tests

Add or update tests:

```text
Code/tests/test_improvement_v6_metrics.py
```

Test:

- MI computation returns finite values.
- Pairwise MI is symmetric.
- MAE floor computation has oracle <= corrupted on average.
- FSL refmean NIfTI exists and has same affine/shape as input.
- High-motion regime actually has larger mean translation L2 than low-motion regime.
- QC CSV contains all methods and all 10 subjects.
- Convergence logs are written when `save_obj_log=True`.
- No NaNs in rhoC, AttenC, FNm, SSIM, MAE.

---

## K. Expected deliverables

At the end, produce:

1. Updated PDF report:
   - timestamped PDF,
   - latest PDF.
2. Updated LaTeX:
   - timestamped `.tex`,
   - latest `.tex`.
3. New audit:
   - `IMPROVEMENTV6_AUDIT.md`
4. New metrics:
   - `metrics/expanded/*_v6.csv`
5. New figures:
   - `figures/expanded/*_v6.png`
6. New summary:
   - `metrics/expanded/improvement_v6_summary.md`

The summary must answer:

- Which thesis-style criteria were added?
- Which missing figures were moved into the report body?
- Did FSL improve with explicit reference?
- Did Adaptive Direct Refine V2 improve over current direct refine?
- Did high-motion simulation produce stronger FC differences?
- Should adaptive iterative be retained, repaired, or deprecated?
- What are the final recommended methods and caveats?

---

## L. Final narrative guidance

Use cautious scientific language.

Acceptable claims:

- “Adaptive Direct Refine and Hybrid remain the strongest practical methods in the current activation-aware benchmark.”
- “FSL default was not a fair final comparator because it did not use the same explicit reference target; the refmean variant is the fairer comparator.”
- “The low-motion regime is suitable for subtle activation-preservation stress testing but is probably too mild for thesis-style FC inflation/cleaning claims.”
- “High-motion stress testing is required before making functional-connectivity cleaning claims.”
- “Adaptive Iterative is unstable in its current form; either repaired V2 or deprecation is recommended.”

Avoid:

- “FSL is globally inferior.”
- “Oracle proves perfect activation recovery.”
- “Higher attenuation above 1 means better preservation.”
- “FC null result means the methods failed.”
- “Adaptive Direct Refine V2 is real-data deployable if it uses the known synthetic activation mask C.”

Regenerate all reports and logs after implementation.
