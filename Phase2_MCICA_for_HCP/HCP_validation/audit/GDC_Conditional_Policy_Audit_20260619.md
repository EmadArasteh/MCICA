# Conditional Gradient-Distortion Correction Policy Audit

- Audit time: `2026-06-19T00:31:52-07:00`
- Project: `/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP`
- Canonical coefficient:
  `/scratch/earasteh/Datasets/HCP_YA_2025/resources/software/gradient_coefficients/coeff_SC72C_Skyra.grad`

## Coefficient-file condition

- Present: **NO**
- Basic validation passed: **NO — file absent**
- SHA-256: `null`
- Authorized source requirement: Siemens or authorized HCP source
- Redistribution allowed by this project: **NO**

No proprietary file contents were read, copied, logged, or stored.

## Selected policy

### Primary

- Mode: `parity`
- Scientific label: **HCP-PARITY / GDC-ENABLED**
- HCP argument: canonical authorized coefficient path
- Current status: **BLOCKED**
- Behavior: fails before processing if the file is absent or invalid; never
  falls back to `NONE`.

### Sensitivity

- Mode: `no-gdc-sensitivity`
- Scientific label: **NO-GDC SENSITIVITY / NON-PARITY**
- HCP argument: `GradientDistortionCoeffs=NONE`
- Current status: **READY FOR DEVELOPMENT**
- Output namespace: `hcp_fmrivolume_no_gdc_nonparity`
- Interpretation: gradient-distortion correction intentionally skipped; not
  reproduction of official HCP minimal preprocessing.

Required warning:

> This result was generated without scanner gradient-nonlinearity correction
> because the proprietary Siemens SC72 coefficient file was not available. It
> is a non-parity sensitivity analysis and must not be reported as
> reproduction of the official HCP minimal preprocessing pipeline.

## Implementation

Created:

- `HCP_validation/config/gdc/hcp_fmrivolume_gdc_parity.yaml`
- `HCP_validation/config/gdc/hcp_fmrivolume_no_gdc_sensitivity.yaml`
- `HCP_validation/workflow/gdc_policy.py`
- `HCP_validation/workflow/prepare_hcp_run.py`
- `HCP_validation/tests/test_gdc_policy.py`
- `HCP_validation/audit/gradient_distortion_status.yaml`

Updated:

- `HCP_validation/config/environment.sh`
- `Dynamic_Adaptive_MCICA_HCP_Extended_Roadmap.md`
- `DYNAMIC_ADAPTIVE_MCICA_METHOD.md`
- `REQUIREMENTS_CHECKLIST.md`

## Safeguards

- GDC mode is mandatory and accepts only `parity` or
  `no-gdc-sensitivity`.
- Parity mode validates the configured path and fails closed.
- No-GDC is opt-in only.
- No-GDC metadata uses null coefficient path/hash and `hcp_parity=false`.
- No-GDC output paths, prefixes, report titles, and captions include explicit
  non-parity labeling.
- Configuration preparation writes metadata only and does not start HCP or
  MCICA processing.

## Remaining blockers

- Authorized Siemens SC72 coefficient file.
- Final QuNex or pinned local production runtime.
- Archive extraction and extracted-tree validation.
- HCP/FSL matrix adapter and frozen initializer.
- Final production configuration and authorized smoke-test workflow.

## Safe checks run

| Check | Result |
|---|---|
| GDC policy unit tests | 9 passed |
| Full repository lightweight pytest suite | 18 passed |
| Python `compileall` for `src`, workflow, and tests | PASS |
| Shell syntax for `environment.sh` and `lock_raw_data.sh` | PASS |
| YAML parsing for both configurations and status record | PASS |
| Explicit no-GDC metadata preparation in temporary storage | PASS; non-parity path/title/warning present; processing flag false |
| Parity request with absent canonical file | Expected fail-closed exit; no fallback |

## Processing statement

No archive extraction, HCP preprocessing, FreeSurfer, FSL production
processing, FIX, ICA, MCICA, or production Slurm job was started.
