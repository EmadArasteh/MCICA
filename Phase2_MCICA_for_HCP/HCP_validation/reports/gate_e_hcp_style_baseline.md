# Gate E — Historical HCP-YA FLIRT-to-SBRef Baseline

## Scientific purpose

Gate E freezes a project-owned, reproducible wrapper around the installed
official HCP/FSL historical 3T HCP-YA motion-estimation implementation. It
does not implement a new motion algorithm.

Primary method:

```text
historical_hcp_ya_flirt_to_sbref_no_gdc_nonparity
```

> Historical 3T HCP-YA FLIRT-to-SBRef motion-estimation baseline,
> reproduced using the installed official HCP/FSL implementation under
> an explicit no-GDC, non-parity configuration.

## Source hierarchy and decision

1. The HCP-YA recommended package preserves original 2014 movement outputs.
2. The installed HCP v5.0.0 example explicitly states 3T HCP-YA used FLIRT.
3. Glasser 2013 describes 6-DOF FLIRT of each frame to SBRef.
4. Current installed defaults use MCFLIRT, which is retained only as an
   unselected future sensitivity option.

The complete decision is in
`HCP_validation/reports/gate_e_motion_method_decision.md`.

## Installed implementation

Runtime:

```text
QuNex: 1.4.3
HCP Pipelines: Post-v5.0.0-2463d59
HCP commit: 2463d59492a4552874f94a318358614b44cce5bc
FSL: 6.0.7.19
```

Official chain:

```text
MotionCorrection.sh
  -> FLIRT branch
  -> global/scripts/mcflirt_acc.sh
  -> FSL flirt
```

Per-frame command:

```bash
flirt -in FRAME -ref SBREF -nosearch -dof 6 \
  -o TEMP_FRAME -paddingsize 1 -omat MAT_FILE
```

The historical command does not explicitly set cost or interpolation.
Frozen FSL 6.0.7.19 therefore supplies:

```text
registration cost: correlation ratio
temporary output interpolation: trilinear
```

No additional motion setting is added.

## Inputs and reference policy

- Two frozen subjects: `151526` high and `792564` mid/near-median.
- Four REST runs per subject; exactly eight units.
- Original unprocessed run is the source.
- The matching run-specific singleton SBRef is the reference.
- No `--fmriref` cross-run reference is used.

```text
cross_run_reference_used: false
fMRIReferenceReg_argument: linear
fMRIReferenceReg_effective_role: NOT_APPLICABLE
```

The `linear` argument satisfies the positional script interface and does not
activate a cross-run registration step.

## No-GDC policy

Current mode:

```text
GradientDistortionCoeffs=NONE
gdc_enabled=false
hcp_parity=false
scientific_label=HCP-STYLE BASELINE / NO-GDC / NON-PARITY
```

Parity fails closed while the authorized Siemens coefficient is absent.
There is no automatic fallback.

## Transform metadata

For every frame:

```text
x_sbref_FSL = MAT_t × x_frame_FSL
```

`MAT_t` is a FLIRT matrix in FSL scaled-mm, fixed-handedness coordinates. It
is not a NIfTI voxel-to-voxel or NIfTI world-to-world affine. Gate E does not
perform that conversion. Gate G subsequently implemented the tested common
NIfTI/world representation.

The `.par` file is produced by `mcflirt_acc.sh` using `avscale`:

```text
tx_mm ty_mm tz_mm rx_deg ry_deg rz_deg
```

Frame zero is an ordinary frame-to-SBRef registration and is not required to
be identity.

## Motion estimation versus image resampling

The official FLIRT path writes a temporary resampled 4D series while
estimating matrices. Gate E validates that series for readability,
dimensions, frame count, TR, and finite header. It is then deleted only
after all motion outputs, diagnostics, provenance, and output validation
pass. On failure, the complete workspace remains.

The temporary series is never a scientific output. Gate I will later compose
GDC, motion, EPI distortion, EPI-to-T1w, and standard-space transforms and
apply one controlled final resampling to original raw frames.

Gate E runs no TOPUP, structural registration, standard-space transform,
FIX, ICA, or final resampling.

## Outputs and diagnostics

Each run records:

- six-column motion parameters;
- 12-column movement regressors and detrended regressors;
- one FLIRT matrix per frame;
- `ecclog`;
- transformed-FOV coverage-count image;
- common transformed-field-of-view coverage mask;
- exact host and official commands;
- resolved configuration;
- complete runtime and script checksums;
- logs, warnings, exit status, and failure details;
- temporary-series validation summary;
- output-validation report.

The coverage-count image and common coverage mask are transformed-field-of-
view diagnostics. Neither is a brain mask. If the installed wrapper does not
retain its internal count image, the runner reconstructs it from the frozen
matrices using the exact installed HCP all-ones/FLIRT coverage algorithm and
records that derivation.

## Provenance

Full SHA-256 values are stored in the frozen configuration, resolved
configuration, per-run provenance, source crosswalk, and dated audit. Large
raw NIfTIs use extracted path, size, and a stable header/affine fingerprint;
the wrapper does not repeatedly hash multi-gigabyte inputs.

The current project directory is not a Git repository. Provenance records:

```text
project_git_commit: null
project_git_status: NOT_A_GIT_REPOSITORY
```

## Tests

The focused suite covers exact discovery, motion-group assignment, missing
inputs, SBRef dimensionality, frame count, TR, fail-closed GDC modes, output
namespace and branch collisions, command rendering, stable configuration
hashing, matrix/output validation, provenance schema, shell executability,
safe-resume rejection, and temporary-output policy.

The real container synthetic smoke uses five asymmetric frames. It verifies
the installed command path and output/provenance plumbing only; it is not a
motion-accuracy experiment.

## Relationship to later gates

- Gate G converts Dynamic and baseline transforms to the common tested
  NIfTI/world convention and now passes implementation/synthetic validation.
- Gate H freezes the Dynamic initializer.
- Gate I owns transform composition and matched one-resampling.
- Gate J owns scientific metrics.

## Acceptance decision

Gate E can be:

```text
PASS — IMPLEMENTATION AND SYNTHETIC VALIDATION
```

only after the complete test and validation command set passes.

```text
Real-data smoke: NOT YET AUTHORIZED
```

No real-data processing or Slurm submission was performed.
