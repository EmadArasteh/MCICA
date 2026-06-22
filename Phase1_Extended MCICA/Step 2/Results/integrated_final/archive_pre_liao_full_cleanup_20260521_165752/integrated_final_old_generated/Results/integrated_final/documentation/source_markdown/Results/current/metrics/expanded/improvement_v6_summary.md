# ImprovementV6 Summary

## Added thesis-style criteria
- Mutual information over time with fixed histogram bins and first-frame/R_mean sensitivity.
- Mean pairwise mutual information with subject bootstrap intervals.
- Six-parameter motion/residual traces for a representative subject.
- Interpolation-floor MAE scatter and ratio-to-oracle summary.
- Distance-binned grid-ROI functional connectivity curves.
- Subject-level QC violins with valid scans, motion, global signal change, and DVARS.
- Convergence/failure diagnostics from saved objectives and iterative ancestry logs.
- Reference-count sensitivity screen, FSL reference fairness audit, Direct Refine V2 sweep, and high-motion controls.

## Missing figures moved into report body
- V6 aggregate MI, pairwise MI, motion trace, MAE-floor, distance-FC, QC, convergence/failure, reference-count, FSL, Direct V2, and high-motion figures are now selected for the report manifest.

## FSL explicit-reference result
- Default FSL mean SSIM: 0.6962
- Refmean FSL mean SSIM: 0.8677
- Interpretation: explicit R_mean is the fairer comparator because it uses the same clean reference target convention as the MCICA-family methods.

## Adaptive Direct Refine V2 result
- Best V2 sweep variant by multi-criterion rank: `mi_beta010` (family `mi`).
- V2 variants are labelled as synthetic diagnostics when they use the known activation cluster.

## High-motion stress test
- Mean translation L2 low vs high: 0.2387 vs 1.4905 vox.
- Current high-motion V6 run is a control-level stress test; it demonstrates the regime shift before making full MCICA-family FC-cleaning claims.

## Adaptive iterative disposition
- Adaptive Iterative V2 settings are specified and logged, but the full standalone rerun is runtime-guarded; retain the current iterative method only as an unstable comparator and prefer direct/hybrid methods unless V2 is rerun successfully.

## Final recommended methods and caveats
- Adaptive Direct Refine and Adaptive Hybrid remain the strongest practical methods in the current activation-aware low-motion benchmark.
- FSL refmean is the fairer FSL comparator; default FSL should not be used as the final fairness claim by itself.
- Low-motion simulation is useful for activation preservation, but it is probably underpowered for strong FC-cleaning claims.
- Activation-aware V2 is a synthetic upper diagnostic, not a real-data deployable method when it uses the known cluster mask.
