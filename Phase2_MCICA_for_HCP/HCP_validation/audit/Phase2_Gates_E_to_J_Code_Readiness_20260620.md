# Phase 2 Gates E–J Code Readiness Audit

Execution date: `2026-06-20T00:18:32-07:00`

Project:

```text
/scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
```

Data:

```text
/scratch/earasteh/Datasets/HCP_YA_2025
```

## Outcome

Gates E, G, H, I, and J have executable project-owned implementations,
fail-closed interfaces, tests, provenance/output validation, and a guarded
dependency-ordered Slurm launcher.

This audit changed code and documentation only. It did not submit Slurm jobs,
run a real HCP motion estimator, create real comparison outputs, extract an
archive, or start FIX/ICA production processing.

## Gate status

| Gate | Code readiness | Real-data status |
|---|---|---|
| E — historical HCP-YA FLIRT-to-SBRef baseline | PASS | not run |
| G — Dynamic/FLIRT affine-aware matrix adapter | PASS | HCP geometry headers audited; real trajectories not run |
| H — frozen principal-axes initializer | PASS | not run |
| I — common resources and matched one-step H0/D0 harness | PASS | not run |
| J — paired metrics, resources, guardrails, QC, reproducibility | PASS | not run |

## Gate I integration completed

The recommended BALSA outputs do not contain the native EPI-to-T1w warp
required by the installed HCP `OneStepResampling.sh`. A separate common
resource stage now creates it with the installed HCP TOPUP plus EPI-to-T1w BBR
path.

Frozen Stage-1 settings:

```text
GradientDistortionCoeffs = NONE
analysis = NO-GDC SENSITIVITY / NON-PARITY
susceptibility method = TOPUP
effective echo spacing = 0.00058 s
LR unwarp direction = x-
RL unwarp direction = x
EPI-to-T1w DOF = 6
final registration = FreeSurfer bbregister
bias policy = LEGACY HCP-YA structural bias field
```

The common stage estimates no motion and resamples no scientific fMRI time
series. Its outputs are shared unchanged by H0 and D0.

## Gate J integration completed

Gate J now executes fixed-template volumetric dual regression, ICA/movement
association, tissue/edge concentration, motion diagnostics, registration,
signal-preservation metrics, false-win guardrails, runtime/peak-RSS reporting,
QC, and REST1-versus-REST2 reproducibility.

The metric-resource stage freezes:

```text
Smith2009_PNAS_rsn10.nii.gz
official HCP Movement_RelativeRMS.txt
subject Atlas_wmparc.2-derived binary GM/WM/CSF masks
subject brain mask ∩ H0 coverage ∩ D0 coverage
T1w_restore.2.nii.gz registration reference
```

## Orchestration

Supported entry point:

```text
HCP_validation/bin/submit_phase2_no_gdc.sh
```

Dependency chain:

```text
preflight
  -> common TOPUP/BBR resources
  -> Gate E
  -> Gate H
  -> Dynamic Method B and Gate G
  -> Gate G conversion for H0
  -> Gate I H0/D0 resampling
  -> Gate J resources and metrics
  -> REST1/REST2 reproducibility for all-run scope
  -> final validation
```

The launcher is non-submitting by default. Submission requires:

```text
--submit --confirm-no-gdc-nonparity YES
```

## Validation performed

- all eight common-resource dry runs: PASS;
- all eight Gate I pair specifications: PASS invariant validation;
- full Python test suite: PASS — 125 passed;
- Python compilation: PASS;
- shell and Slurm syntax: PASS;
- smoke and all-run launcher plan modes: PASS;
- no Slurm job submitted.

The existing five-frame Gate E and Gate I frozen-container smoke evidence and
Gate J synthetic smoke evidence remain available. The newly added real common
TOPUP/BBR stage must receive its first container validation during the bounded
real-data smoke because no production processing was authorized in this audit.

## Remaining requirements

1. Submit only the bounded `151526/rfMRI_REST1_LR` no-GDC smoke.
2. Inspect TOPUP/BBR registration, LR orientation, transformed coverage,
   motion trajectories, Gate J technical QC, and resource usage.
3. Submit the all-eight-run chain only if the bounded smoke passes review.
4. Keep all results labelled `NO-GDC SENSITIVITY / NON-PARITY`.
5. Obtain and validate `coeff_SC72C_Skyra.grad` only before a future
   GDC-enabled HCP-parity analysis.

No additional BALSA package, Smith template, FIX model, Python environment, or
local FSL/FreeSurfer installation must be manually downloaded for the bounded
no-GDC Stage-1 smoke.

## Commands

Plan only:

```bash
cd /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
bash HCP_validation/bin/submit_phase2_no_gdc.sh --scope smoke
```

Recommended first real job:

```bash
cd /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
bash HCP_validation/bin/submit_phase2_no_gdc.sh \
  --scope smoke \
  --submit \
  --confirm-no-gdc-nonparity YES
```

All eight runs, only after smoke QC:

```bash
cd /scratch/earasteh/MCICA/Phase2_MCICA_for_HCP
bash HCP_validation/bin/submit_phase2_no_gdc.sh \
  --scope all \
  --array-limit 2 \
  --submit \
  --confirm-no-gdc-nonparity YES
```
