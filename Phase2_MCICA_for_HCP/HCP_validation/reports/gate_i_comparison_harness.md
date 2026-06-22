# Gate I — Isolated H0/D0 One-Resampling Harness

Date: `2026-06-19`

Status:

```text
PASS — IMPLEMENTATION AND SYNTHETIC CONTAINER VALIDATION
```

Real-data smoke:

```text
NOT YET AUTHORIZED
```

## Frozen branches

```text
H0 = historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity
D0 = adaptive_dynamic_mcica_B_confidence_adaptive_no_gdc_nonparity
```

Only the per-frame motion matrix directory may differ.

## Final resampling contract

The project-owned harness invokes the installed:

```text
/opt/HCP/HCPpipelines/fMRIVolume/scripts/OneStepResampling.sh
```

with:

```text
GradientDistortionCoeffs = NONE
zero relative GDC warp
fMRIReferenceReg_argument = linear
fMRIReferenceReg_effective_role = NOT_APPLICABLE
wb-resample = FALSE
interpolation = FSL applywarp spline
scientific resampling count = one per original frame
```

The frozen transform order is:

1. zero no-GDC relative warp;
2. per-frame source-to-SBRef FLIRT matrix;
3. EPI-distortion/EPI-to-T1w warp;
4. T1w-to-standard warp.

The Gate E temporary series is forbidden as an input.

## Validation

| Check | Result |
|---|---|
| Exact eight-run dry-run | **PASS — 8/8** |
| Gate I tests | **PASS — 11 passed** |
| Installed script checksum | **PASS** |
| Shell and Python syntax | **PASS** |
| H0/D0 non-motion invariant check | **PASS** |
| Five-frame frozen-container smoke | **PASS** |
| One spline resampling per frame | **PASS** |
| Zero no-GDC warp validation | **PASS** |
| Common transformed-FOV coverage mask | **PASS** |
| Identical-motion branch equality | **PASS — max absolute difference 0** |
| Collision refusal | **PASS** |
| Hash-matched safe resume | **PASS** |
| Contract-mismatch resume refusal | **PASS** |

The synthetic output shape was `[9,10,11,5]`, with TR retained at
approximately `0.72 s`. No real HCP frame was processed and no Slurm job was
submitted.

