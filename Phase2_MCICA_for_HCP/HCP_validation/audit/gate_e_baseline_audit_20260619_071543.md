# Gate E Baseline Audit

Audit timestamp: `2026-06-19T07:15:47-07:00`

## Acceptance

```text
Gate E: PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION
Real-data smoke: NOT YET AUTHORIZED
First remaining failed gate: Gate G
Production processing started: NO
```

No Slurm job was submitted. No complete HCP run, TOPUP, structural
registration, FIX, ICA, fMRISurface, or eight-run comparison was run.

## Frozen method

```text
method_id:
historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity

description:
Historical 3T HCP-YA FLIRT-to-SBRef motion-estimation baseline,
reproduced using the installed official HCP/FSL implementation under
an explicit no-GDC, non-parity configuration.
```

FLIRT is primary. MCFLIRT is an unselected future sensitivity option.

Each run uses its own SBRef:

```text
cross_run_reference_used: false
fMRIReferenceReg_argument: linear
fMRIReferenceReg_effective_role: NOT_APPLICABLE
```

Matrix contract:

```text
x_sbref_FSL = MAT_t × x_frame_FSL
```

The matrices are FLIRT matrices in FSL scaled-mm, fixed-handedness
coordinates. Gate E makes no NIfTI voxel/world conversion claim.

## Runtime and installed scripts

```text
QuNEx: 1.4.3
HCP Pipelines: Post-v5.0.0-2463d59
HCP commit: 2463d59492a4552874f94a318358614b44cce5bc
FSL: 6.0.7.19
FreeSurfer: 6.0.0
Workbench: 2.1.0
Python in container: 3.12.11
FSL_FIXDIR: /opt/fsl/fsl/bin
```

Full SHA-256:

```text
QuNex SIF
af05be53fd3d4e70c28a12b6fa6d8f5429a5b7ac2a34ac8e106d97dc497d1b34

GenericfMRIVolumeProcessingPipeline.sh
1a4dc8c9928d5c04fe638cba0570d33ff7f66cacd124fd3e971d4f972cc08547

MotionCorrection.sh
5a8a39fcd77219cbcea2c496ee96dffbb5c3e44f1edd946546a3666c50a08bcb

mcflirt.sh
76a7dca4ea95122a6f0a0442ea0f7fb31fe2cc3162aa530c8ec52d4d041e2a0d

mcflirt_acc.sh
146187c008da2358c05f67e89cd14b9d6c343bc5ca0b75ce5bb30cbf981f014a
```

## Source and project checksums

```text
Glasser 2013 paper
567901babdff7d2a7d18c708fb927c5fb62caafeccd55d3a325e19fc30516481

Roadmap used for the decision
9589c7a8b9b00329b6bf7b8045bbd51036cedf6b3ca48ab1a2adc8cf3027bbae

Dynamic method document used for the decision
30a2d7fce0a4761cdf7f95741769c233001215d2e2c954f905114e33a8802716

Roadmap after Gate E update
f31c1dee5a54c93cd82b4d578160bc274513035d80b1407a7abd0b3225e49562

Dynamic method document after Gate E update
a8dee0a3408a43f0ead978ec6b5e1988297792a9e91a61387fc4ecccaf072bb1

Checklist before Gate E modification
97886d16bd55e6881592bb105bf63d9959d95cdf709717329fdca1cfab607a2d

Checklist after Gate E modification
24cfb880744f69e62441de46ec1b49045424128a32c327574a8b4a3903a7f380

Gate E configuration file
d96df04435774c7454f0c39093f606e3cec9942aceed9e06cfb1793dc75a7dab

Gate E configuration contract
4c240e122f2cbe649d4b4ebb8dae31fd81ac539a6eb24fb18ed9e6602cfb8eae

Host wrapper
bc9b4050bee90727ac96bff0e7ab8a587c7c743a87e48d401ecdafd78ff35480

Container runner
7e343996334f5ae52a23ca76607c9acc92ba72489897032218dc3936f8f45ae2

Provenance schema
e90839a37af21c8f542901c3f023fb26c7059751bf897d9590b98a111897081d

Eight-run manifest
f08f42e6217b02ec54e69c392beeb1579d0f90fd347d75c023baba6c2cd5efe2

Eight dry-run record
461e168bfdecfe45d38ff7910c4281375aed561566012bcecf12c42347945fde
```

The project is not a Git worktree; run provenance records a null project
commit and `NOT_A_GIT_REPOSITORY`.

## Validation results

```text
Eight-run discovery: PASS — 8 unique units
Input validation: PASS — 8/8
792564 motion group: mid
No-GDC resolution: PASS — GradientDistortionCoeffs=NONE
Parity fail-closed: PASS — expected nonzero while coefficient is absent
Installed-script checksum verification: PASS
Eight no-GDC dry-runs: PASS — processing_started=false for all
Python compileall: PASS
Shell/Slurm bash -n: PASS
Full pytest: PASS — 40 passed
```

## Synthetic container smoke

Fixture:

```text
5 asymmetric frames
24 × 22 × 18
TR 0.72 seconds
run-specific singleton SBRef
```

Result:

```text
container invocation: PASS
installed official FLIRT branch: PASS
motion parameter rows: 5
matrix count: 5
movement regressors: PASS
ecclog: retained
transformed-FOV coverage diagnostics: retained
temporary resampled series validation: PASS
temporary resampled series deleted after validation: YES
output validation: PASS
```

Smoke provenance SHA-256:

```text
a83858dac341ad9de0141d03996193c6aa216455119e6642c3f6ccbf80c18775
```

Smoke output-validation SHA-256:

```text
28461f9cfa7eb84934f24edbd047669a38ec88f3b9116d25d40903d37918ae2c
```

The smoke verifies invocation and output plumbing only. It is not evidence
of motion-estimation accuracy.

## Remaining work

- Gate G: common affine-aware NIfTI/world matrix adapter.
- Gate H: frozen per-volume Dynamic initializer.
- Gate I: common transform composition and matched final resampling.
- Gate J: executable scientific metric suite.
- Authorized bounded real-data smoke.
- Future HCP parity after the Siemens coefficient is received and validated.
