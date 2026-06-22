# Gate J — Executable Paired Metrics

Date: `2026-06-20`

Status:

```text
PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION
REAL HCP DATA — NOT RUN
```

## Frozen analysis

The primary Stage-1 analysis is fixed-template volumetric dual regression with
the ten-component `Smith2009_PNAS_rsn10.nii.gz` template. H0 and D0 receive
the same template, registration reference, tissue masks, shared spatial mask,
reference movement trace, metric code, and thresholds.

The reference motion trace is the official per-run HCP
`Movement_RelativeRMS.txt`. Branch-derived Power and Jenkinson FD are
diagnostic only and are not substituted for the frozen external trace.

## Executable metrics

- component association with the external movement trace at lags `-1, 0, +1`;
- GM, WM, CSF, and brain-edge concentration;
- network time-course amplitude;
- spatial FWHM and normalized edge sharpness;
- temporal SD, tSNR, lag-1 autocorrelation, effective temporal degrees of
  freedom, and GM BOLD variance;
- registration normalized cross-correlation and normalized mutual
  information;
- failed/censored-frame accounting;
- branch motion diagnostics;
- runtime, CPU time, peak process RSS, and explicit missing resource fields;
- REST1-versus-REST2 spatial correlation, thresholded Dice, and
  connectivity reliability;
- false-win guardrails for contamination reductions accompanied by excessive
  smoothing or signal loss.

Primary missing values are not imputed. Optional unavailable resource values
are serialized as `NA` with a reason.

## Frozen resources

`gate_j_resources.py` builds one branch-identical resource set per
subject/run:

- all ten Smith 2009 components;
- official HCP movement trace;
- binary GM, WM, and CSF hard masks derived from
  `MNINonLinear/ROIs/Atlas_wmparc.2.nii.gz`;
- subject brain mask intersected with H0 and D0 all-frame transformed
  coverage;
- `T1w_restore.2.nii.gz` registration reference.

The tissue weights are binary hard masks (`float32` 0/1), not probabilistic
segmentations.

## Outputs

```text
component_metrics.tsv
subject_summary.tsv
motion_metrics.tsv
reproducibility_metrics.tsv
runtime_metrics.tsv
resource_metrics.tsv
failures.tsv
analysis_config.yaml
guardrails.json
technical_qc.json
qc_report.md
provenance.json
output_validation.json
H0_dual_regression_timecourses.npy
D0_dual_regression_timecourses.npy
H0_dual_regression_maps.npy
D0_dual_regression_maps.npy
```

Passing technical QC is not a claim that D0 is better than H0. Scientific
interpretation begins only after the real-data outputs and guardrails are
reviewed.
